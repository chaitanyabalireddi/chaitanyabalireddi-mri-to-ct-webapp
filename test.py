"""
Utility functions for managing image directories and file operations.
This module handles directory creation, cleanup, and image file management.
"""

import os
from typing import List
from pathlib import Path

# # path = 'Checkpoint/epoch1/'
# # if os.path.exists(path) is False:
# #     print("False!")
# #     os.makedirs(path)

# print(list(next(os.walk('TTST'))))

# dirs = sorted(list(next(os.walk('TTST'))[1]),key = lambda x: int(x[5:-1]))
# print(dirs,dirs[0])

# # shutil.rmtree('TTST/'+dirs[0])


# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import numpy as np

# # Make an example plot with two subplots...
# fig = plt.figure()
# ax1 = fig.add_subplot(2,1,1)
# ax1.plot(range(10), 'b-')

# ax2 = fig.add_subplot(2,1,2)
# ax2.plot(range(20), 'r^')
# plt.show()
# fig.savefig("Img_Dir/ab.png")

# dirs = sorted(list(next(os.walk('Img_Dir'))[2]),key = lambda x: int(x[:-4]))
# print(dirs)
# raise Exception('errrr')

def check_dir(directory_path: str) -> None:
    """
    Check if a directory exists and create it if it doesn't.
    
    Args:
        directory_path: Path to the directory to check/create
    """
    Path(directory_path).mkdir(parents=True, exist_ok=True)

def cleanup_old_images(
    img_dir: str,
    max_capacity: int = 4,
    file_extension: str = '.png'
) -> None:
    """
    Remove oldest images when directory exceeds capacity.
    
    Args:
        img_dir: Directory containing images
        max_capacity: Maximum number of images to keep
        file_extension: File extension of images to manage
    """
    # Get sorted list of image files
    image_files = sorted(
        [f for f in os.listdir(img_dir) if f.endswith(file_extension)],
        key=lambda x: int(x[:-len(file_extension)])
    )
    
    # Remove oldest files if exceeding capacity
    while len(image_files) >= max_capacity:
        oldest_file = image_files.pop(0)
        os.remove(os.path.join(img_dir, oldest_file))

def main() -> None:
    """Main function to manage image directory."""
    img_dir = 'Img_Dir/'
    check_dir(img_dir)
    cleanup_old_images(img_dir)

if __name__ == '__main__':
    main()

