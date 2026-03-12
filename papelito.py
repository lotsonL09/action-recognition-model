import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import numpy as np
import cv2
import json
import os


root=os.getcwd()

json_path=os.path.join(root,"resultados_especiales","bs_100_rgb_10_frames","results.json")

with open(json_path,'r') as f:
    data=json.load(f)

train_acc_data=data["train_acc"] 
train_acc_data_percent= [ i*100 for i in train_acc_data]



print(train_acc_data_percent)

num_epochs=len(train_acc_data)


y_min = 0
y_max = 120

train_acc_plot=[]


for epoch in range(num_epochs):

    train_acc_plot.append(train_acc_data_percent[epoch])
    fig, ax = plt.subplots()
    canvas = FigureCanvas(fig)

    ax.plot(train_acc_plot, label="Loss", color='blue')
    ax.set_title(f"Epoch {epoch+1}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True)

    ax.set_xlim(0, num_epochs)
    ax.set_ylim(y_min, y_max)

    canvas.draw()
    buf = canvas.buffer_rgba()
    image = np.asarray(buf)
    plt.close(fig)

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    cv2.imshow("Loss Evolution", image_bgr)

    if cv2.waitKey(100) & 0xFF == 27:
        break

