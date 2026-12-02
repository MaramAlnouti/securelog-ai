# SecureLog-AI
This project analyzes login events and helps detect suspicious authentication activities. The system uses generated login data to simulate normal and malicious behavior.

# Current Progress
Created the project structure
Set up Python virtual environment
Installed required libraries
Implemented login data generator
Generated events.csv and labels.csv datasets

# Dataset
The generated dataset contains:

50 user accounts
14 days of activity
Normal login behavior
Simulated attack scenarios

# Attack Scenarios
Brute Force
Password Spraying
Impossible Travel
Success After Multiple Failures

# Notes
Attack labels are stored separately in labels.csv to avoid exposing attack information during model training.