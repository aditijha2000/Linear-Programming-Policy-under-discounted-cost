from PIL import Image
import matplotlib.pyplot as plt

# Load the saved image
img = Image.open("score_function_avg_cost_new.png")

# Display the image
plt.imshow(img)
plt.axis('off')

# Overlay y=x diagonal
height, width = img.size
plt.plot([0, width], [height, 0], 'r--', linewidth=2)  # diagonal across the image

plt.show()