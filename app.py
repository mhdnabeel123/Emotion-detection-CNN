import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
from utils.helpers import EmotionDetector, EMOTIONS
import matplotlib.pyplot as plt
import time
from auth import register_user, login_user, get_user_stats
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import random

# ========== SESSION STATE INITIALIZATION ==========
def initialize_session_state():
    """Initialize all session state variables"""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'current_user' not in st.session_state:
        st.session_state.current_user = None
    if 'webcam_active' not in st.session_state:
        st.session_state.webcam_active = False
    if 'theme' not in st.session_state:
        st.session_state.theme = "light"
    if 'custom_layout' not in st.session_state:
        st.session_state.custom_layout = {
            'show_stats': True,
            'show_history': True,
            'show_quick_actions': True
        }
    if 'session_history' not in st.session_state:
        st.session_state.session_history = []
    if 'emotion_stats' not in st.session_state:
        st.session_state.emotion_stats = {emotion: 0 for emotion in EMOTIONS.values()}
    if 'quiz_score' not in st.session_state:
        st.session_state.quiz_score = 0
    if 'quiz_question' not in st.session_state:
        st.session_state.quiz_question = 0
    if 'quick_action' not in st.session_state:
        st.session_state.quick_action = None

# Page configuration
st.set_page_config(
    page_title="Emotion Detection AI",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern CSS with better colors
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 800;
    }
    
    .feature-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 10px 0;
        border: 1px solid #e0e0e0;
    }
    
    .emotion-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 5px 0;
        text-align: center;
    }
    
    .success-box {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        color: #155724;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        color: #856404;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    .error-box {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        color: #721c24;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state at the very beginning
initialize_session_state()

# ========== THEME SYSTEM ==========
def apply_theme():
    if st.session_state.theme == "dark":
        st.markdown("""
        <style>
        .stApp {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        .feature-card {
            background: #262730;
            color: #FAFAFA;
            border: 1px solid #424242;
        }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        .stApp {
            background-color: #FFFFFF;
            color: #31333F;
        }
        .feature-card {
            background: white;
            color: #31333F;
        }
        </style>
        """, unsafe_allow_html=True)

# ========== SESSION HISTORY ==========
def update_session_history(emotion, confidence, image_type="photo", people_count=1):
    """Update session history with new detection"""
    timestamp = datetime.now()
    entry = {
        'timestamp': timestamp,
        'emotion': emotion,
        'confidence': confidence,
        'image_type': image_type,
        'people_count': people_count
    }
    st.session_state.session_history.append(entry)
    
    # Update emotion statistics
    st.session_state.emotion_stats[emotion] += 1

# ========== REAL-TIME VIDEO PROCESSING ==========
def real_time_video_processing(detector):
    st.header("🎬 Real-time Video Emotion Detection")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class='feature-card'>
            <h3>Continuous Video Analysis</h3>
            <p>Get real-time emotion detection from your camera feed</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Video processing controls
        processing_mode = st.radio(
            "Processing Mode",
            ["Single Frame", "Continuous"],
            key="video_mode"
        )
        
        if processing_mode == "Continuous":
            fps = st.slider("Processing Speed (FPS)", 1, 10, 3)
            st.info(f"Processing at {fps} frames per second")
        
        # Camera input for video processing
        video_frames = st.camera_input(
            "Start video analysis",
            key="video_camera",
            help="Keep your face in frame for continuous analysis"
        )
        
        if video_frames:
            if processing_mode == "Continuous":
                process_continuous_video(detector, video_frames, fps)
            else:
                process_single_video_frame(detector, video_frames)
    
    with col2:
        st.markdown("""
        <div class='feature-card'>
            <h3>📊 Live Metrics</h3>
            <div id="live-metrics"></div>
        </div>
        """, unsafe_allow_html=True)
        
        # Live emotion counter
        if st.session_state.session_history:
            recent_emotions = [entry['emotion'] for entry in st.session_state.session_history[-10:]]
            emotion_counts = pd.Series(recent_emotions).value_counts()
            
            for emotion, count in emotion_counts.items():
                st.metric(f"{emotion.split()[0]}", count)

def process_continuous_video(detector, video_frame, fps):
    """Process continuous video frames"""
    try:
        with st.spinner("🔄 Processing video feed..."):
            # Convert frame to OpenCV format
            image = Image.open(video_frame)
            image_np = np.array(image.convert('RGB'))
            
            # Detect emotions
            results = detector.predict_emotion(image_np)
            
            if results:
                # Update session history for each detected face
                for result in results:
                    update_session_history(
                        result['emotion'], 
                        result['confidence'],
                        "video",
                        len(results)
                    )
                
                # Display results
                output_image = detector.draw_predictions(image_np, results)
                st.image(output_image, caption="Live Video Analysis", use_column_width=True)
                
                # Show group analysis if multiple people
                if len(results) > 1:
                    show_group_analysis(results)
                
                st.success(f"✅ Detected {len(results)} face(s) in video frame")
            else:
                st.warning("No faces detected in video frame")
                
    except Exception as e:
        st.error(f"Video processing error: {str(e)}")

def process_single_video_frame(detector, video_frame):
    """Process single video frame"""
    process_camera_image(detector, video_frame)

# ========== MULTI-PERSON GROUP ANALYSIS ==========
def show_group_analysis(results):
    """Analyze emotions in group settings"""
    st.markdown("""
    <div class='feature-card'>
        <h3>👥 Group Emotion Analysis</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Calculate group metrics
    emotions = [result['emotion'] for result in results]
    confidences = [result['confidence'] for result in results]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        dominant_emotion = max(set(emotions), key=emotions.count)
        st.metric("Dominant Mood", dominant_emotion.split()[0])
    
    with col2:
        avg_confidence = np.mean(confidences)
        st.metric("Avg Confidence", f"{avg_confidence:.1%}")
    
    with col3:
        mood_diversity = len(set(emotions))
        st.metric("Mood Diversity", mood_diversity)
    
    # Emotion distribution in group
    emotion_counts = pd.Series(emotions).value_counts()
    fig = px.pie(
        values=emotion_counts.values,
        names=emotion_counts.index,
        title="Group Emotion Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

# ========== EMOTION HISTORY & ANALYTICS ==========
def show_emotion_analytics():
    st.header("📈 Emotion History & Analytics")
    
    if not st.session_state.session_history:
        st.info("No emotion data collected yet. Start detecting emotions to see analytics!")
        return
    
    # Convert history to DataFrame
    history_df = pd.DataFrame(st.session_state.session_history)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Timeline of emotions
        st.subheader("Emotion Timeline")
        if len(history_df) > 1:
            history_df['time'] = history_df['timestamp'].dt.strftime('%H:%M:%S')
            fig = px.line(
                history_df, 
                x='time', 
                y='confidence',
                color='emotion',
                title="Emotion Confidence Over Time"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Emotion statistics
        st.subheader("Emotion Distribution")
        emotion_counts = history_df['emotion'].value_counts()
        fig = px.bar(
            x=emotion_counts.values,
            y=emotion_counts.index,
            orientation='h',
            title="Most Frequent Emotions"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed analytics
    st.subheader("📊 Detailed Analytics")
    
    analytics_col1, analytics_col2, analytics_col3 = st.columns(3)
    
    with analytics_col1:
        total_detections = len(history_df)
        st.metric("Total Detections", total_detections)
    
    with analytics_col2:
        avg_confidence = history_df['confidence'].mean()
        st.metric("Average Confidence", f"{avg_confidence:.1%}")
    
    with analytics_col3:
        unique_emotions = history_df['emotion'].nunique()
        st.metric("Unique Emotions", unique_emotions)
    
    # Export data
    if st.button("📥 Export Emotion Data"):
        csv = history_df.to_csv(index=False)
        st.download_button(
            "Download CSV",
            csv,
            "emotion_history.csv",
            "text/csv"
        )

# ========== EMOTION TRAINING & GAMES ==========
def emotion_training_games():
    st.header("🎮 Emotion Training & Games")
    
    tab1, tab2, tab3 = st.tabs(["🎯 Emotion Quiz", "🎲 Emotion Match", "📚 Training"])
    
    with tab1:
        emotion_quiz_game()
    
    with tab2:
        emotion_matching_game()
    
    with tab3:
        emotion_training()

def emotion_quiz_game():
    """Interactive emotion recognition quiz"""
    st.subheader("🎯 Emotion Recognition Quiz")
    
    # Emotion images and correct answers
    quiz_data = [
        {"emotion": "Happy 😄", "description": "Identify the happy expression"},
        {"emotion": "Sad 😢", "description": "Identify the sad expression"},
        {"emotion": "Angry 😠", "description": "Identify the angry expression"},
        {"emotion": "Surprise 😲", "description": "Identify the surprised expression"}
    ]
    
    if st.session_state.quiz_question < len(quiz_data):
        current_q = quiz_data[st.session_state.quiz_question]
        
        st.write(f"**Question {st.session_state.quiz_question + 1}: {current_q['description']}**")
        
        # Multiple choice options
        options = ["Happy 😄", "Sad 😢", "Angry 😠", "Surprise 😲", "Neutral 😐", "Fear 😨", "Disgust 🤢"]
        random.shuffle(options)
        
        selected = st.radio("Select the correct emotion:", options, key=f"quiz_{st.session_state.quiz_question}")
        
        if st.button("Submit Answer"):
            if selected == current_q['emotion']:
                st.session_state.quiz_score += 1
                st.success("✅ Correct!")
            else:
                st.error(f"❌ Incorrect. The correct answer was: {current_q['emotion']}")
            
            st.session_state.quiz_question += 1
            time.sleep(1)
            st.rerun()
    else:
        st.success(f"🎉 Quiz Complete! Your score: {st.session_state.quiz_score}/{len(quiz_data)}")
        if st.button("🔄 Restart Quiz"):
            st.session_state.quiz_score = 0
            st.session_state.quiz_question = 0
            st.rerun()

def emotion_matching_game():
    """Emotion matching memory game"""
    st.subheader("🎲 Emotion Matching Game")
    
    st.info("Match emotion pairs to test your recognition skills!")
    st.write("Game implementation coming soon...")

def emotion_training():
    """Emotion recognition training"""
    st.subheader("📚 Emotion Recognition Training")
    
    st.markdown("""
    <div class='feature-card'>
        <h4>Learn to Recognize Emotions</h4>
        <p>Study these common facial expressions:</p>
        <ul>
            <li>😄 <b>Happy</b>: Raised cheeks, crow's feet around eyes</li>
            <li>😢 <b>Sad</b>: Downturned mouth, inner eyebrows raised</li>
            <li>😠 <b>Angry</b>: Lowered eyebrows, tightened lips</li>
            <li>😲 <b>Surprise</b>: Raised eyebrows, wide eyes</li>
            <li>😨 <b>Fear</b>: Wide eyes, stretched mouth</li>
            <li>🤢 <b>Disgust</b>: Wrinkled nose, raised upper lip</li>
            <li>😐 <b>Neutral</b>: Relaxed facial muscles</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ========== CUSTOMIZABLE DASHBOARD ==========
def customizable_dashboard(detector, user_stats):
    st.header("🎛️ Customizable Dashboard")
    
    # Layout customization
    st.subheader("Dashboard Layout")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        show_stats = st.checkbox("Show Statistics", value=st.session_state.custom_layout['show_stats'])
    
    with col2:
        show_history = st.checkbox("Show Recent History", value=st.session_state.custom_layout['show_history'])
    
    with col3:
        show_actions = st.checkbox("Show Quick Actions", value=st.session_state.custom_layout['show_quick_actions'])
    
    # Update layout preferences
    st.session_state.custom_layout.update({
        'show_stats': show_stats,
        'show_history': show_history,
        'show_quick_actions': show_actions
    })
    
    # Render customized dashboard
    if show_stats:
        show_dashboard_stats(detector, user_stats)
    
    if show_history:
        show_recent_history()
    
    if show_actions:
        show_quick_actions()

def show_dashboard_stats(detector, user_stats):
    """Customizable statistics section"""
    st.subheader("📊 Live Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_detections = len(st.session_state.session_history)
        st.metric("Total Detections", total_detections)
    
    with col2:
        if st.session_state.session_history:
            recent_confidence = np.mean([entry['confidence'] for entry in st.session_state.session_history[-5:]])
            st.metric("Recent Accuracy", f"{recent_confidence:.1%}")
    
    with col3:
        unique_emotions = len(set([entry['emotion'] for entry in st.session_state.session_history]))
        st.metric("Emotions Detected", unique_emotions)
    
    with col4:
        status = "Active" if detector else "Offline"
        st.metric("AI Status", status)

def show_recent_history():
    """Show recent emotion detections"""
    st.subheader("🕒 Recent Activity")
    
    if st.session_state.session_history:
        recent_entries = st.session_state.session_history[-5:]
        
        for entry in reversed(recent_entries):
            time_str = entry['timestamp'].strftime("%H:%M:%S")
            emotion = entry['emotion'].split()[0]
            confidence = entry['confidence']
            
            st.write(f"**{time_str}** - {emotion} ({confidence:.1%})")
    else:
        st.info("No recent activity")

def show_quick_actions():
    """Quick action buttons"""
    st.subheader("⚡ Quick Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📸 Take Photo", use_container_width=True):
            st.session_state.quick_action = "photo"
    
    with col2:
        if st.button("🎬 Start Video", use_container_width=True):
            st.session_state.quick_action = "video"

# ========== EXISTING FUNCTIONS (UPDATED) ==========
def login_page():
    """Login page with unique widget keys"""
    st.markdown('<h1 class="main-header">😊 EmotionAI Detector</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("<div class='feature-card'>", unsafe_allow_html=True)
        
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
        
        with tab1:
            st.subheader("Welcome Back")
            
            # Login form with unique keys
            with st.form("login_form"):
                email = st.text_input(
                    "Email", 
                    placeholder="your.email@example.com",
                    key="login_email"
                )
                password = st.text_input(
                    "Password", 
                    type="password", 
                    placeholder="Enter your password",
                    key="login_password"
                )
                login_btn = st.form_submit_button("Login", use_container_width=True)
                
                if login_btn:
                    if email and password:
                        with st.spinner("Authenticating..."):
                            success, message = login_user(email, password)
                            if success:
                                st.session_state.authenticated = True
                                st.session_state.current_user = email
                                st.success("Login successful!")
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error(message)
                    else:
                        st.warning("Please fill in all fields")
        
        with tab2:
            st.subheader("Create Account")
            
            # Register form with unique keys
            with st.form("register_form"):
                name = st.text_input(
                    "Full Name", 
                    placeholder="Enter your full name",
                    key="register_name"
                )
                email = st.text_input(
                    "Email", 
                    placeholder="your.email@example.com",
                    key="register_email"
                )
                password = st.text_input(
                    "Password", 
                    type="password", 
                    placeholder="Create a password",
                    key="register_password"
                )
                confirm_password = st.text_input(
                    "Confirm Password", 
                    type="password", 
                    placeholder="Confirm your password",
                    key="register_confirm_password"
                )
                register_btn = st.form_submit_button("Create Account", use_container_width=True)
                
                if register_btn:
                    if name and email and password and confirm_password:
                        if password != confirm_password:
                            st.error("Passwords do not match!")
                        else:
                            with st.spinner("Creating account..."):
                                success, message = register_user(email, password, name)
                                if success:
                                    st.success("Account created! Please login.")
                                else:
                                    st.error(message)
                    else:
                        st.warning("Please fill in all fields")
        
        st.markdown("</div>", unsafe_allow_html=True)

def show_dashboard(model_available, user_stats):
    """Dashboard"""
    st.header("📊 Dashboard")
    
    # Stats cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="feature-card" style="text-align: center;">
            <div style="font-size: 2rem;">🎭</div>
            <h4>7 Emotions</h4>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card" style="text-align: center;">
            <div style="font-size: 2rem;">⚡</div>
            <h4>Real-time</h4>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card" style="text-align: center;">
            <div style="font-size: 2rem;">🔍</div>
            <h4>AI Powered</h4>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        status = "Active" if model_available else "Offline"
        emoji = "✅" if model_available else "❌"
        st.markdown(f"""
        <div class="feature-card" style="text-align: center;">
            <div style="font-size: 2rem;">{emoji}</div>
            <h4>{status}</h4>
        </div>
        """, unsafe_allow_html=True)
    
    # Emotions grid
    st.header("🎭 Detected Emotions")
    emotions = list(EMOTIONS.values())
    
    emotion_cols = st.columns(4)
    for idx, emotion in enumerate(emotions):
        with emotion_cols[idx % 4]:
            emoji = emotion.split()[-1]
            name = emotion.split()[0]
            st.markdown(f"""
            <div class="emotion-card">
                <div style="font-size: 1.5rem;">{emoji}</div>
                <div style="font-size: 0.9rem;">{name}</div>
            </div>
            """, unsafe_allow_html=True)

def image_emotion_detection(detector):
    """Enhanced image analysis with session tracking"""
    st.header("📷 Image Emotion Analysis")
    
    if detector is None:
        st.error("❌ Emotion detector is not available.")
        return
    
    uploaded_file = st.file_uploader(
        "Upload Image", 
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image with visible faces",
        key="image_uploader"
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption="Original Image", use_column_width=True)
        
        with st.spinner("Processing image..."):
            image_np = np.array(image.convert('RGB'))
            results = detector.predict_emotion(image_np)
            
            if results:
                output_image = detector.draw_predictions(image_np, results)
                with col2:
                    st.image(output_image, caption="Detection Results", use_column_width=True)
                    st.success(f"✅ Detected {len(results)} face(s)")
                    
                    # Update session history
                    for result in results:
                        update_session_history(
                            result['emotion'], 
                            result['confidence'],
                            "image",
                            len(results)
                        )
                    
                    # Show group analysis if multiple people
                    if len(results) > 1:
                        show_group_analysis(results)
                    
                    for i, result in enumerate(results):
                        with st.expander(f"Face {i+1} - {result['emotion']} ({result['confidence']:.1%})"):
                            # Emotion distribution chart
                            fig, ax = plt.subplots(figsize=(8, 4))
                            emotions = [e.split()[0] for e in EMOTIONS.values()]
                            confidences = result['all_predictions']
                            
                            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']
                            bars = ax.bar(emotions, confidences, color=colors)
                            
                            ax.set_ylabel('Confidence')
                            ax.set_ylim(0, 1)
                            plt.xticks(rotation=45)
                            
                            for bar, confidence in zip(bars, confidences):
                                height = bar.get_height()
                                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                                       f'{confidence:.1%}', ha='center', va='bottom')
                            
                            st.pyplot(fig)
            else:
                st.warning("No faces detected in the image.")

def real_time_detection(detector):
    """Updated real-time detection with session tracking"""
    st.header("🎥 Live Emotion Detection")
    
    if detector is None:
        st.error("Emotion detector is not available for live detection.")
        return
    
    st.success("🎯 AI Model Ready for Live Detection!")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class='feature-card'>
            <h3>🎬 Real-time Analysis</h3>
            <p>Click below to activate your camera and take a photo for instant emotion analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        camera_image = st.camera_input(
            "Take a picture for real-time emotion analysis",
            key="live_camera_input",
            help="Position your face clearly and click here to take a photo"
        )
        
        if camera_image is not None:
            with st.spinner("🤖 AI is analyzing emotions..."):
                try:
                    image = Image.open(camera_image)
                    image_np = np.array(image.convert('RGB'))
                    
                    results = detector.predict_emotion(image_np)
                    
                    if results:
                        # Update session history
                        for result in results:
                            update_session_history(
                                result['emotion'], 
                                result['confidence'],
                                "photo",
                                len(results)
                            )
                        
                        st.success(f"✅ Detected {len(results)} face(s)")
                        
                        # Show group analysis if multiple people
                        if len(results) > 1:
                            show_group_analysis(results)
                        
                        for i, result in enumerate(results):
                            col_a, col_b = st.columns([1, 2])
                            
                            with col_a:
                                emotion = result['emotion']
                                confidence = result['confidence']
                                st.markdown(f"""
                                <div style="background: #667eea; color: white; padding: 15px; border-radius: 10px; text-align: center;">
                                    <div style="font-size: 2rem;">{emotion.split()[-1]}</div>
                                    <div style="font-weight: bold;">{emotion.split()[0]}</div>
                                    <div>{confidence:.1%}</div>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            with col_b:
                                fig, ax = plt.subplots(figsize=(8, 3))
                                emotions = [e.split()[0] for e in EMOTIONS.values()]
                                confidences = result['all_predictions']
                                
                                ax.bar(emotions, confidences, color='skyblue')
                                ax.set_ylabel('Confidence')
                                ax.set_ylim(0, 1)
                                plt.xticks(rotation=45)
                                st.pyplot(fig)
                    else:
                        st.warning("No faces detected. Please ensure your face is visible.")
                        
                except Exception as e:
                    st.error(f"Error processing camera image: {str(e)}")
        else:
            st.info("Click the camera area above to start detection")
    
    with col2:
        st.markdown("""
        <div class='feature-card'>
            <h3>💡 Tips for Best Results</h3>
            <ul style='color: #666;'>
                <li>Good lighting conditions</li>
                <li>Face the camera directly</li>
                <li>Clear facial visibility</li>
                <li>Neutral background</li>
                <li>Steady camera position</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

def show_analytics(user_stats):
    """Analytics page"""
    st.header("📊 User Analytics")
    
    if user_stats:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h4>👤 Profile</h4>
                <p>Name: {}</p>
                <p>Email: {}</p>
            </div>
            """.format(user_stats['name'], st.session_state.current_user), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-card">
                <h4>📅 Activity</h4>
                <p>Logins: {}</p>
                <p>Joined: {}</p>
            </div>
            """.format(user_stats['login_count'], user_stats['registration_date'][:10]), unsafe_allow_html=True)
        
        with col3:
            last_login = user_stats.get('last_login', 'Never')[:10]
            st.markdown(f"""
            <div class="feature-card">
                <h4>⏰ Recent</h4>
                <p>Last Login: {last_login}</p>
                <p>Status: Active</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No user data available")

def show_about():
    """About page"""
    st.header("ℹ️ About EmotionAI")
    
    st.markdown("""
    <div class="feature-card">
        <h3>AI-Powered Emotion Detection</h3>
        <p>Real-time facial emotion recognition using deep learning.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4>🛠️ Technology Stack</h4>
            <ul>
                <li>TensorFlow & Keras</li>
                <li>OpenCV</li>
                <li>Streamlit</li>
                <li>Python</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>🎭 Features</h4>
            <ul>
                <li>Real-time detection</li>
                <li>Multi-face analysis</li>
                <li>User authentication</li>
                <li>Beautiful UI</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

def show_settings():
    """Settings page"""
    st.header("⚙️ Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Detection Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            0.1, 1.0, 0.7,
            help="Minimum confidence level to show results"
        )
    
    with col2:
        st.subheader("Data Management")
        if st.button("Clear Session History"):
            st.session_state.session_history = []
            st.session_state.emotion_stats = {emotion: 0 for emotion in EMOTIONS.values()}
            st.success("Session history cleared!")

# Initialize emotion detector
@st.cache_resource
def load_emotion_detector():
    try:
        detector = EmotionDetector()
        return detector, None
    except Exception as e:
        return None, str(e)

def check_model_status():
    """Check if model files exist and are valid"""
    model_files = [
        'model/best_emotion_model.h5',
        'model/emotion_model.h5'
    ]
    
    status = {}
    for model_file in model_files:
        if os.path.exists(model_file):
            file_size = os.path.getsize(model_file)
            status[model_file] = {
                'exists': True,
                'size': file_size,
                'valid': file_size > 0
            }
        else:
            status[model_file] = {
                'exists': False,
                'size': 0,
                'valid': False
            }
    
    return status

def process_camera_image(detector, camera_image):
    """Process camera image for real-time detection"""
    try:
        image = Image.open(camera_image)
        image_np = np.array(image.convert('RGB'))
        
        results = detector.predict_emotion(image_np)
        
        if results:
            # Update session history
            for result in results:
                update_session_history(
                    result['emotion'], 
                    result['confidence'],
                    "photo",
                    len(results)
                )
            
            return results
        return None
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None

# ========== UPDATED MAIN APP ==========
def main_app():
    """Enhanced main application"""
    # Apply selected theme
    apply_theme()
    
    st.markdown('<h1 class="main-header">EmotionAI Detector</h1>', unsafe_allow_html=True)
    
    # User welcome
    user_stats = get_user_stats(st.session_state.current_user)
    if user_stats:
        st.markdown(f"""
        <div class="success-box">
            👋 Welcome back, {user_stats['name']}! 
            Logins: {user_stats['login_count']}
        </div>
        """, unsafe_allow_html=True)
    
    # Enhanced sidebar with new features
    with st.sidebar:
        st.header("🎯 Navigation")
        
        app_mode = st.radio(
            "Choose Mode",
            [
                "🏠 Dashboard", 
                "📷 Image Analysis", 
                "🎬 Video Processing",  # NEW
                "🎥 Live Detection",
                "📈 Analytics",        # NEW
                "🎮 Training Games",   # NEW
                "🎛️ Custom Dashboard", # NEW
                "⚙️ Settings",
                "ℹ️ About"
            ],
            key="nav_radio"
        )
        
        st.markdown("---")
        
        # Theme selector
        st.header("🎨 Theme")
        theme = st.radio(
            "Select Theme",
            ["Light", "Dark", "Auto"],
            key="theme_selector",
            index=0 if st.session_state.theme == "light" else 1
        )
        st.session_state.theme = theme.lower()
        
        st.markdown("---")
        st.header("🔧 System Status")
        
        # Model status
        detector, error = load_emotion_detector()
        if detector:
            st.success("✅ AI Model Ready")
        else:
            st.error("❌ Model Unavailable")
        
        # Session stats
        total_detections = len(st.session_state.session_history)
        st.metric("Session Detections", total_detections)
        
        if st.button("🚪 Logout", use_container_width=True, key="logout_btn"):
            st.session_state.authenticated = False
            st.session_state.current_user = None
            st.session_state.webcam_active = False
            st.rerun()
    
    # Load detector
    detector, error = load_emotion_detector()
    if error:
        st.error(f"Model Error: {error}")
    
    # Enhanced page routing
    if app_mode == "🏠 Dashboard":
        show_dashboard(detector is not None, user_stats)
    elif app_mode == "📷 Image Analysis":
        image_emotion_detection(detector)
    elif app_mode == "🎬 Video Processing":  # NEW
        real_time_video_processing(detector)
    elif app_mode == "🎥 Live Detection":
        real_time_detection(detector)
    elif app_mode == "📈 Analytics":        # NEW
        show_emotion_analytics()
    elif app_mode == "🎮 Training Games":   # NEW
        emotion_training_games()
    elif app_mode == "🎛️ Custom Dashboard": # NEW
        customizable_dashboard(detector, user_stats)
    elif app_mode == "⚙️ Settings":
        show_settings()
    elif app_mode == "ℹ️ About":
        show_about()

def main():
    """Main application"""
    # Initialize session state first
    initialize_session_state()
    
    if not st.session_state.authenticated:
        login_page()
    else:
        main_app()

if __name__ == "__main__":
    main()