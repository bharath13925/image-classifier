import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.imagenet_utils import preprocess_input, decode_predictions
import os
import sys
import glob
import re
import numpy as np
from flask import Flask,redirect,url_for,request,render_template
from werkzeug.utils import secure_filename
app=Flask(__name__)
model_path='vgg19.keras'
model=load_model(model_path)

def model_predict(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224)) # Loads the image from the given path and Resizes it to 224 × 224 pixels

    # Preprocessing the image
    x = image.img_to_array(img) #  Converts the image into a NumPy array as (224,224,3) as (height,width,RGB Channels)
    # x = np.true_divide(x, 255)
    x = np.expand_dims(x, axis=0) # converts shape from (224,224,3) to (1,224,224,3) as the neural networks expect the batch input

    # Be careful how your trained model deals with the input
    # otherwise, it won't make correct prediction!
    x = preprocess_input(x) # converts RGB -> BGR 

    preds = model.predict(x)
    return preds

@app.route('/', methods=['GET'])
def index():
    # Main page
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        # Get the file from post request
        f = request.files['file'] # get the file from the html form field

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__) # cuurrent python file location folder where your flask app exists
        file_path = os.path.join(
            basepath, 'uploads', secure_filename(f.filename)) # secure images inside an uploads/ folder and the secure_filename() is for the remove dnagerous characters and makes the filename safe for servers
        f.save(file_path)

        # Make prediction
        preds = model_predict(file_path, model) # calls your custom function and give the prediction probabilities as class indexes 

        # Process your result for human 
        pred_class = decode_predictions(preds, top=1)   # converts numeric probabilities into human-readable labels uses the ImageNet Decode mapping
        # the above model_predict gives the class indexes that one can the transformed into the class labels using the decode_predictions
        result = str(pred_class[0][0][1])               # Convert to string as pred_class[0] -> first image , [0] -> top prediction , [1] -> class name
        return result
    return None



if __name__=='__main__':
    app.run(debug=True)