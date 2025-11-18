#!/bin/bash

# Activate virtual environment and run the program
source .venv/bin/activate
python drowsiness_detection.py "$@"