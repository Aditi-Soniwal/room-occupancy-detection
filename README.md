# Room Occupancy Detection Using Machine Learning

## About the Project

This project uses machine learning to predict whether a room is occupied or not based on environmental sensor readings.

The model uses features such as temperature, humidity, light, CO2 level, and humidity ratio to classify room occupancy.

## Dataset

The dataset used in this project is the **Room Occupancy Detection Dataset** from the UCI Machine Learning Repository.

The dataset contains sensor readings collected at different times along with the occupancy status.

### Features Used

* Temperature
* Humidity
* Light
* CO2
* HumidityRatio

### Target

* `0` - Not Occupied
* `1` - Occupied

## Machine Learning Algorithm

A **Random Forest Classifier** is used for this project.

The dataset is divided into:

* 80% training data
* 20% testing data

The model is trained using the training data and then tested on unseen testing data.

## Results

The model achieved an accuracy of approximately:

**99.69%**

The project also evaluates the model using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### Confusion Matrix

The confusion matrix obtained from the test data was:

```text
[[1282    4]
 [   1  342]]
```

This shows that the model correctly classified most of the test samples.

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Matplotlib
* Seaborn

## Project Structure

```text
Room-Occupancy-Detection/
│
├── datatraining.txt
├── room_occupancy.py
├── confusion_matrix.png
├── requirements.txt
└── README.md
```

## How to Run

1. Install Python.
2. Clone or download this repository.
3. Open the project folder in VS Code or a terminal.
4. Install the required libraries:

```bash
pip install -r requirements.txt
```

5. Run the Python program:

```bash
python room_occupancy.py
```

The program will train the Random Forest classifier, make predictions, display the accuracy and generate the confusion matrix.

## Conclusion

The Random Forest model was able to classify room occupancy with high accuracy using environmental sensor data. The results show that features such as light, CO2, temperature and humidity can be useful for detecting whether a room is occupied.
