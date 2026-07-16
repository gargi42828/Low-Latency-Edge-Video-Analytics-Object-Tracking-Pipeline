import cv2
import time
import streamlit as st
from ultralytics import YOLO

# --- MULTI-COLUMN & PAGE LAYOUT SETUP ---
st.set_page_config(
    page_title="Edge Vision Pipeline",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- INJECTING CUSTOM HTML & CSS FOR THEME UPGRADE ---
st.markdown("""
    <style>
        /* Base application background optimization */
        .stApp {
            background-color: #0d1117;
            color: #c9d1d9;
        }
        
        /* Glassmorphism Title Container styling */
        .header-container {
            background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
            padding: 2rem;
            border-radius: 12px;
            border: 1px solid #374151;
            margin-bottom: 2rem;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }
        .header-title {
            color: #38bdf8 !important;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            font-weight: 700;
            margin: 0;
        }
        
        /* Custom Custom metric tracking cards */
        .metric-card {
            background: #161b22;
            border-radius: 8px;
            border: 1px solid #30363d;
            padding: 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
            transition: transform 0.2s ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            border-color: #38bdf8;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #8b949e;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .metric-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #f0f6fc;
            margin-top: 0.25rem;
        }
        
        /* Dynamic Class Stream Styling */
        .class-badge {
            background-color: rgba(56, 189, 248, 0.1);
            color: #38bdf8;
            padding: 0.35rem 0.75rem;
            border-radius: 20px;
            border: 1px solid rgba(56, 189, 248, 0.3);
            font-weight: 600;
            display: inline-block;
            margin: 0.25rem;
        }
    </style>
""", unsafe_allow_html=True)

# --- HEADER SECTION ---
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">⚡ Low-Latency Edge Video Analytics Pipeline</h1>
        <p style="color: #8b949e; margin-top: 0.5rem; margin-bottom: 0;">
            High-performance object tracking architecture using YOLO & ByteTrack optimization engines.
        </p>
    </div>
""", unsafe_allow_html=True)

# --- SIDEBAR CONTROL CONTROL INTERFACE ---
with st.sidebar:
    st.markdown("<h3 style='color: #38bdf8;'>🔧 Pipeline Options</h3>", unsafe_allow_html=True)
    st.markdown("Configure core processing components below.")
    st.markdown("---")
    
    # User-adjustable camera index parameter
    camera_index = st.number_input("Hardware Device Index", min_value=0, max_value=5, value=0, step=1)
    
    st.markdown("---")
    start_button = st.button("🚀 Start Live Pipeline", use_container_width=True, type="primary")
    stop_button = st.button("🛑 Terminate Process", use_container_width=True)

# --- CORE ENGINE CORE ALLOCATION ---
@st.cache_resource
def load_optimized_engine():
    return YOLO("yolo11n.pt")

model = load_optimized_engine()

# --- MAIN PAGE CORE SECTIONS ---
left_col, right_col = st.columns([2, 1])

with left_col:
    st.markdown("<h4 style='color: #f0f6fc;'>🎥 Real-Time Stream Engine</h4>", unsafe_allow_html=True)
    video_window = st.empty()

with right_col:
    st.markdown("<h4 style='color: #f0f6fc;'>📈 System Infrastructure Metrics</h4>", unsafe_allow_html=True)
    
    # Metric targets references placeholders
    latency_block = st.empty()
    fps_block = st.empty()
    
    st.markdown("<h4 style='color: #f0f6fc; margin-top: 2rem;'>🏷️ Active Class Allocations</h4>", unsafe_allow_html=True)
    counts_block = st.empty()

# --- STREAM PROCESSING LOOPS ---
if start_button:
    cap = cv2.VideoCapture(int(camera_index))
    
    while cap.isOpened() and not stop_button:
        process_start = time.time()
        
        ret, frame = cap.read()
        if not ret:
            st.error("Hardware Device Stream Fault. Check index verification parameters or platform usage locks.")
            break
            
        # Execute Real-Time Object Tracking Pipeline
        results = model.track(source=frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        # Format Frame Configurations
        render_frame = results[0].plot()
        render_frame = cv2.cvtColor(render_frame, cv2.COLOR_BGR2RGB)
        
        # Telemetry Core Computations
        inference_time = (time.time() - process_start) * 1000
        processed_fps = 1000 / inference_time if inference_time > 0 else 0
        
        # Dynamically inject HTML cards with computing telemetry parameters
        latency_block.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Pipeline Processing Delay</div>
                <div class="metric-value" style="color: #10b981;">{inference_time:.1f} ms</div>
            </div>
        """, unsafe_allow_html=True)
        
        fps_block.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Pipeline Frame Velocity</div>
                <div class="metric-value" style="color: #6366f1;">{int(processed_fps)} FPS</div>
            </div>
        """, unsafe_allow_html=True)
        
        # Render the updated dynamic tracking frame
        video_window.image(render_frame, channels="RGB", use_container_width=True)
        
        # Compute individual item class counts
        if results[0].boxes and results[0].boxes.cls is not None:
            detected_items = results[0].boxes.cls.cpu().numpy()
            class_map = model.names
            tally = {}
            for class_id in detected_items:
                label_name = class_map[int(class_id)]
                tally[label_name] = tally.get(label_name, 0) + 1
            
            badge_html = "<div style='margin-top: 0.5rem;'>"
            for name, amount in tally.items():
                badge_html += f"<span class='class-badge'>{name.upper()} × {amount}</span>"
            badge_html += "</div>"
            
            counts_block.markdown(badge_html, unsafe_allow_html=True)
        else:
            counts_block.markdown("<p style='color: #8b949e; font-style: italic;'>Analyzing active zone coordinates...</p>", unsafe_allow_html=True)

    cap.release()