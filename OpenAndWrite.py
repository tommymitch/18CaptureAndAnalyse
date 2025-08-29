import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import ximu3csv
from sklearn.metrics import confusion_matrix, classification_report
import seaborn

import csv

from sklearn.metrics import accuracy_score

@dataclass(frozen=True)
class Tap:
    surface: str
    seconds: np.ndarray
    timeseries: np.ndarray

def csv_to_taps(surface: str):
    seconds, accelerometer = read_data(surface)
    return get_taps(surface, seconds, accelerometer)

def read_data(surface: str) -> Tuple[np.ndarray, np.ndarray]:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataNathan", surface)
    devices = ximu3csv.read(path, ximu3csv.DataMessageType.INERTIAL)

    device = ximu3csv.zero_first_timestamp(devices)[0]

    seconds = device.inertial.timestamp / 1e6

    accelerometer = device.inertial.accelerometer.xyz
    return seconds, accelerometer

def get_taps(surface: str, seconds, accelerometer: np.ndarray) -> List[Tap]:
    magnitude = np.linalg.norm(accelerometer, axis=1)

    return [
        Tap(
            surface,
            seconds[s:e],
            magnitude[s:e],
        )
        for s, e in detect_impacts(seconds, magnitude)
    ]

def detect_impacts(seconds: np.ndarray, magnitude: np.ndarray) -> List[Tuple[int, int]]:
    sample_rate = 1 / np.median(np.diff(seconds))
    THRESHOLD = 2  # 3 g
    HOLDOFF =  int(sample_rate / 2)  # 500 ms
    ATTACK = int(sample_rate / 20)  # 50 ms
    DECAY = int(sample_rate / 10)  # 100 ms

    threshold_exceeded = magnitude > THRESHOLD

    threshold_exceeded = np.maximum.reduce([np.roll(threshold_exceeded, i) for i in range(HOLDOFF + 1)], axis=0)  # extend true values forward in time by IMPACT_HOLDOFF period

    threshold_indices = np.where((threshold_exceeded & ~np.roll(threshold_exceeded, 1)))[0]  # index of each false to true transition

    start_indices = threshold_indices - ATTACK
    end_indices = threshold_indices + DECAY

    if True:
        plt.plot(seconds, magnitude)
        plt.plot([seconds[0], seconds[-1]], [THRESHOLD, THRESHOLD])
        for index, (impact_start, impact_end) in enumerate(zip(start_indices, end_indices)):
            plt.fill_between([seconds[impact_start], seconds[impact_end]], np.min(magnitude), np.max(magnitude), color="tab:green", alpha=0.2)
        plt.show()

    return [(s, e) for s, e in zip(start_indices, end_indices)]

surfaces = ["soft", "medium", "hard", "airtaps", "tapup", "air"]

soft_taps = csv_to_taps(surfaces[0])
medium_taps = csv_to_taps(surfaces[1])
hard_taps = csv_to_taps(surfaces[2])
air_taps = csv_to_taps(surfaces[3])
tapup_taps = csv_to_taps(surfaces[4])
# tapup_taps = csv_to_taps(surfaces[5])


print (type (soft_taps[0]))

for tap in soft_taps:
    print (tap.surface == "hard")
    print(tap.surface)
    print (tap.seconds)
    print (tap.timeseries)

plt.plot (soft_taps[1].timeseries)
plt.show()

import csv
with open('numbers.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        for tap in soft_taps:
            writer.writerow([0] + tap.timeseries.tolist())
        for tap in medium_taps:
            writer.writerow([1] + tap.timeseries.tolist())
        for tap in hard_taps:
            writer.writerow([2] + tap.timeseries.tolist())
        for tap in air_taps:
            writer.writerow([3] + tap.timeseries.tolist())
        for tap in tapup_taps:
            writer.writerow([4] + tap.timeseries.tolist())
