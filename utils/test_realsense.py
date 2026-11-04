import pyrealsense2 as rs
import cv2
import numpy as np

def display_realsense_images():
    """
    Display RGB and depth images from Intel RealSense D435i camera.
    Press 'q' to quit.
    """
    # Create a pipeline
    pipeline = rs.pipeline()

    #Filters
    temporal_filter = rs.temporal_filter()
    # Filter parameters (tuned for static scene stability)
    temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)  # Lower = stronger temporal smoothing (0.2-0.5)
    temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0) # Reset history if depth jump > 20mm

    hole_filling_filter = rs.hole_filling_filter()
    # Hole filling modes: 0 = Fill from left, 1 = Farthest from around, 2 = Nearest from around
    # Mode 1 (farthest) or Mode 2 (nearest) prevent artificial forward-projections at object edges
    hole_filling_filter.set_option(rs.option.holes_fill, 2)
    
    # Create a config and configure the pipeline to stream
    config = rs.config()
    
    # Get the device product line to determine if it's a D400 device
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    device_product_line = str(device.get_info(rs.camera_info.product_line))
    
    # Configure depth and color streams
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 15)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    
    # Start streaming
    pipeline.start(config)
    
    # Create align object for aligning depth to color
    align_to = rs.stream.color
    align = rs.align(align_to)
    
    print(f"Camera: {device_product_line}")
    print("Streaming RGB and Depth images. Press 'q' to quit.")
    
    try:
        while True:
            # Wait for a coherent pair of frames: depth and color
            frames = pipeline.wait_for_frames()
            
            # Align the depth frame to color frame
            aligned_frames = align.process(frames)
            
            # Get aligned frames
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            if depth_frame:
                depth_frame = temporal_filter.process(depth_frame)
                depth_frame = hole_filling_filter.process(depth_frame)
            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # Apply colormap on depth image (image must be converted to 8-bit per channel first)
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03), 
                cv2.COLORMAP_JET
            )
            
            # Stack both images horizontally for display
            images = np.hstack((color_image, depth_colormap))
            
            # Display the images
            cv2.imshow('RealSense D435i - RGB (left) and Depth (right)', images)
            
            # Break on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        # Stop streaming
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    display_realsense_images()