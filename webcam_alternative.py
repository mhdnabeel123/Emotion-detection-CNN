# webcam_alternative.py
import streamlit as st
import cv2
import threading
import queue
import time

class WebcamStream:
    def __init__(self, stream_id=0):
        self.stream_id = stream_id
        self.vcap = cv2.VideoCapture(stream_id)
        if not self.vcap.isOpened():
            raise ValueError("Unable to open video source", stream_id)
        
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True
        self.thread.start()

    def _update(self):
        while not self.stop_event.is_set():
            ret, frame = self.vcap.read()
            if not ret:
                break
            if not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        return self.q.get()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.vcap.release()

def webcam_alternative():
    """Alternative webcam implementation"""
    if 'webcam' not in st.session_state:
        try:
            st.session_state.webcam = WebcamStream()
            st.session_state.webcam_active = True
        except Exception as e:
            st.error(f"Could not start webcam: {e}")
            return
    
    if st.session_state.webcam_active:
        st.write("📹 Webcam is active...")
        
        # Placeholder for webcam feed
        placeholder = st.empty()
        
        stop_button = st.button("Stop Webcam")
        if stop_button:
            st.session_state.webcam.stop()
            st.session_state.webcam_active = False
            st.rerun()
        
        # Display webcam feed
        try:
            frame = st.session_state.webcam.read()
            if frame is not None:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                placeholder.image(frame_rgb, caption="Live Webcam Feed", use_column_width=True)
        except Exception as e:
            st.error(f"Webcam error: {e}")