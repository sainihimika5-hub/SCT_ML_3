import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

data = []
labels = []

categories = ['Cat', 'Dog']

for category in categories:

    path = os.path.join("dataset", category)

    label = categories.index(category)

    for img in os.listdir(path):

        try:
            img_path = os.path.join(path, img)

            image = cv2.imread(img_path)

            image = cv2.resize(image, (64,64))

            image = image.flatten()

            data.append(image)

            labels.append(label)

        except:
            pass

data = np.array(data)
labels = np.array(labels)

print("Images Loaded:", len(data))

X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

model = SVC(kernel='linear')

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy*100)

cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Cat','Dog']
)

disp.plot()

plt.savefig("confusion_matrix.png")

plt.show()