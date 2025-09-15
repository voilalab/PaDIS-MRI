import numpy as np
import os
import sys

# Ensure BART tools are in the path
# Make sure this matches the path in your evaluator script
os.environ['TOOLBOX_PATH'] = '/home/rohan/bart/bart-0.9.00'
sys.path.append(os.path.join(os.environ['TOOLBOX_PATH'], 'python'))
from bart import bart
import cfl

# 1. Create a test array with known, distinct dimensions (Coil, Height, Width)
#    We use a non-symmetrical shape to make the output unambiguous.
test_shape = (16, 384, 320) 
test_array = np.zeros(test_shape, dtype=np.complex64)
test_filename = 'test_dims'

print(f"Creating a test file '{test_filename}.cfl' with NumPy shape: {test_array.shape}\n")
cfl.writecfl(test_filename, test_array)

# 2. Use the 'bart show' command to see how BART interprets the dimensions
print("--- Output from 'bart show': ---")
os.system(f"bart show {test_filename}")
print("---------------------------------")

# Clean up the test files
os.remove(f"{test_filename}.cfl")
os.remove(f"{test_filename}.hdr")