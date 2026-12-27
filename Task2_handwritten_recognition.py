import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np 
from PIL import Image,ImageOps

#load the MNIST dataset
(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()
print("Dataset loaded Successfully!")
print("Training images:",x_train.shape)
print("Testing images:",x_test.shape)
#normalize the image
x_train=x_train/255.0
x_test=x_test/255.0
print("Image Normalization Completed")
#build the model
model=tf.keras.Sequential([tf.keras.layers.Flatten(input_shape=(28,28)),tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dense(10,activation='softmax')])
print("model Created Successfully! ")
#compile the model
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
print("Model compiled Successfully!")
# train the model
history=model.fit(x_train,y_train,epochs=5,validation_split=0.1)
print("model training Completed!")
#evaluate the model
test_loss,test_accuracy=model.evaluate(x_test,y_test)
print("Test Accuracy:",test_accuracy*100,"%")
print("Test Loss:",test_loss)
#Make a prediction
predictions=model.predict(x_test)
#display the predicted digit
predicted_digit=np.argmax(predictions[0])
print("predicted Digit:",predicted_digit)
print("Actual Digit:",y_test[0])
#Save the trained model
model.save("handwritten_digit_model.keras")
print("Model Saved Sucessufully!")
#Custom User Input
print("\n--- Custom Handwritten Digit Recognition---")
image_path=input("Enter handwritten digit image path:")
#open the user image
img=Image.open(image_path).convert('L')
#Invert image(black digit on white background)
img=ImageOps.invert(img)
#Resize image to 28*28
img=img.resize((28,28))
#normalize image
img_array=np.array(img)/255.0
#prepare image for prediction
img_array=img_array.reshape(1,28,28)
#predict digit
user_prediction=model.predict(img_array)
predicted_digit=np.argmax(user_prediction)
print("user input prediction:",predicted_digit)
#display user image
plt.imshow(img,cmap='gray')
plt.title(f"Predicted Digit:{predicted_digit}")

plt.axis('off')
plt.show()

