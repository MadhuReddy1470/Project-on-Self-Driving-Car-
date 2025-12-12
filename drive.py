import socketio
import eventlet
import numpy as np
from flask import Flask
from keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import cv2
from keras.losses import MeanSquaredError  # Ensure loss function compatibility

# Initialize the SocketIO server
sio = socketio.Server()

# Initialize Flask app
app = Flask(__name__)  # '__main__'

# Define speed limit
speed_limit = 10

# Preprocess the image
def img_preprocess(img):
    """
    Preprocess the input image for the model.
    1. Crop the unnecessary parts of the image (top 60 pixels and bottom 25 pixels).
    2. Convert to YUV color space.
    3. Apply Gaussian blur to reduce noise.
    4. Resize to the input size of the model (200x66).
    5. Normalize pixel values to [0, 1].
    """
    img = img[60:135, :, :]  # Crop
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)  # Convert to YUV
    img = cv2.GaussianBlur(img, (3, 3), 0)  # Apply Gaussian blur
    img = cv2.resize(img, (200, 66))  # Resize
    img = img / 255.0  # Normalize
    return img

# Handle telemetry data
@sio.on('telemetry')
def telemetry(sid, data):
    """
    Receives telemetry data, preprocesses the image, predicts steering angle,
    calculates throttle, and sends control commands back.
    """
    # Get the current speed from telemetry
    speed = float(data['speed'])
    
    # Decode the image from base64
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    
    # Preprocess the image
    image = img_preprocess(image)
    image = np.array([image])
    
    # Predict steering angle
    steering_angle = float(model.predict(image))
    
    # Calculate throttle
    throttle = 1.0 - (speed / speed_limit)
    
    # Log the output
    print(f'Steering Angle: {steering_angle}, Throttle: {throttle}, Speed: {speed}')
    
    # Send control signals
    send_control(steering_angle, throttle)

# Handle connection
@sio.on('connect')
def connect(sid, environ):
    """
    Handles a new connection to the server.
    """
    print('Client Connected')
    send_control(0, 0)  # Initialize with zero control signals

# Send control commands
def send_control(steering_angle, throttle):
    """
    Sends steering angle and throttle commands to the simulator.
    """
    sio.emit('steer', data={
        'steering_angle': str(steering_angle),
        'throttle': str(throttle)
    })

if __name__ == '__main__':
    # Load the trained model with custom objects (if required)
    try:
        model = load_model('model/model.h5', custom_objects={'mse': MeanSquaredError()})
    except Exception as e:
        print(f"Error loading model: {e}")
        exit(1)

    # Wrap Flask app with SocketIO middleware
    app = socketio.Middleware(sio, app)
    
    # Start the server
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
