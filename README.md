# WORKSHOP 5 – LICENSE PLATE DETECTION USING OPENCV AND HAAR CASCADE CLASSIFIER
## Name : Raha Priya Dharshini M
## Reg No.: 212224240124
## Aim
To detect vehicle license plates in an image using the Haar Cascade Classifier and blur the detected license plate regions using OpenCV.

## Software Requirements
- Python
- OpenCV
- Matplotlib
- Jupyter Notebook

## Procedure

1. Import the required libraries: OpenCV, Matplotlib, urllib, and os.
2. Specify the Haar Cascade XML file path and its download URL.
3. Download the XML file if it is not already available.
4. Read the vehicle image using `cv2.imread()`.
5. Load the Haar Cascade classifier using `cv2.CascadeClassifier()`.
6. Convert the input image into grayscale using `cv2.cvtColor()`.
7. Detect license plates using `detectMultiScale()` with a scale factor of 1.1 and minimum neighbours of 4.
8. Create a copy of the original image.
9. Extract each detected license plate region and apply Gaussian Blur using a 51 × 51 kernel.
10. Print the total number of detected license plates.
11. Display the final image with blurred license plate regions using Matplotlib.

## Code
```

import cv2
import matplotlib.pyplot as plt
import urllib.request
import os

# Step 1: Download Haar Cascade XML file
xml_path = "haarcascade_russian_plate_number.xml"

url = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_russian_plate_number.xml"

if not os.path.exists(xml_path):
    urllib.request.urlretrieve(url, xml_path)

# Step 2: Read the input image
img = cv2.imread("car.jpg")

# Step 3: Load Haar Cascade classifier
plate_cascade = cv2.CascadeClassifier(xml_path)

print("Image loaded:", img is not None)
print("Cascade loaded:", not plate_cascade.empty())

# Step 4: Detect license plates
if img is not None and not plate_cascade.empty():

    # Convert image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect number plates
    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4
    )

    # Create a copy of the original image
    result = img.copy()

    # Blur detected number plates
    for (x, y, w, h) in plates:
        roi = result[y:y+h, x:x+w]
        result[y:y+h, x:x+w] = cv2.GaussianBlur(
            roi, (51, 51), 0
        )

    # Display total number of plates
    print("Total number plates detected:", len(plates))

    # Display final output
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title("Number Plate Detection and Blurring")
    plt.axis("off")
    plt.show()
```
## Output

### License Plate Detection and Blurring

<img width="1400" height="677" alt="image" src="https://github.com/user-attachments/assets/f5e7fb96-490f-4e28-9f9a-444e74a3f126" />


## Result
Thus, vehicle license plate detection and blurring were successfully implemented using OpenCV and the Haar Cascade Classifier.
