from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from flask_mysqldb import MySQL
from werkzeug.security import generate_password_hash, check_password_hash
import base64
import numpy as np
import cv2
import os
from frames import *
from displayTumor import DisplayTumor  # Adjusted import
from predictTumor import *  # Ensure this is correctly implemented

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# MySQL configuration
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'root'
app.config['MYSQL_DB'] = 'brain_tumor_detection'

mysql = MySQL(app)

@app.route('/')
def home():
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = generate_password_hash(request.form['password'])
        cursor = mysql.connection.cursor()
        cursor.execute("INSERT INTO users(username, email, password) VALUES(%s, %s, %s)", (username, email, password))
        mysql.connection.commit()
        cursor.close()
        return redirect(url_for('home'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        cursor = mysql.connection.cursor()
        cursor.execute("SELECT * FROM users WHERE username=%s", (username,))
        user = cursor.fetchone()
        cursor.close()
        if user and check_password_hash(user[3], password):
            session['username'] = username
            return redirect(url_for('brain_tumor_detection'))
        else:
            return 'Invalid credentials'
    return render_template('login.html')

@app.route('/brain_tumor_detection')
def brain_tumor_detection():
    return render_template('brain_tumor_detection.html')

@app.route('/detect', methods=['POST'])
def detect():
    image_data = request.form['image_data']
    
    try:
        header, encoded = image_data.split(",", 1)
    except ValueError:
        return "Invalid image data", 400
    
    data = base64.b64decode(encoded)
    
    # Convert the byte data to a NumPy array and then to an image
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Perform tumor detection
    result = predictTumor(img)  # Implement your prediction logic

    # Create a response based on the result
    if result > 0.5:
        detection_message = "Tumor Detected"
    else:
        detection_message = "No Tumor"

    return detection_message

@app.route('/view_tumor_region', methods=['POST'])
def view_tumor_region():
    data = request.get_json()
    image_data = data['image_data']
    
    try:
        header, encoded = image_data.split(",", 1)
    except ValueError:
        return jsonify({"error": "Invalid image data"}), 400
    
    data = base64.b64decode(encoded)
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Check if the input image is valid
    if img is None or img.size == 0:
        return jsonify({"error": "Input image is empty"}), 400

    # Create an instance of DisplayTumor
    display_tumor_instance = DisplayTumor()
    
    # Process the image
    display_tumor_instance.readImage(img)
    display_tumor_instance.removeNoise()
    tumor_region_img = display_tumor_instance.displayTumor()

    # Check if the processed image is valid
    if tumor_region_img is None or tumor_region_img.size == 0:
        return jsonify({"error": "Tumor region image is empty"}), 400

    # Save the tumor region image
    tumor_image_path = 'static/tumor_region.png'
    cv2.imwrite(tumor_image_path, tumor_region_img)

    # Return the URL of the tumor region image
    return jsonify({"image_url": f"/{tumor_image_path}"})

if __name__ == '__main__':
    app.run(debug=True)
