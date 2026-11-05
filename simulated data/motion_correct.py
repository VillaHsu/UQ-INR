import os
import cv2
import numpy as np

# Define directories
over_misaligned_dir = './over_misaligned/'
under_focused_dir = './under_focused/'
composite_correction_dir = './composite_correction/'

# Create composite correction directory if it doesn’t exist
if not os.path.exists(composite_correction_dir):
    os.makedirs(composite_correction_dir)

# Get list of filenames from over_misaligned directory
filenames = os.listdir(over_misaligned_dir)

for filename in filenames:
    over_path = os.path.join(over_misaligned_dir, filename)
    under_path = os.path.join(under_focused_dir, filename)

    # Check if corresponding under_focused image exists
    if not os.path.exists(under_path):
        print(f"Warning: {filename} not found in under_focused_dir. Skipping.")
        continue

    # Read images as grayscale
    img1 = cv2.imread(under_path, cv2.IMREAD_GRAYSCALE)  # underfocused
    img2 = cv2.imread(over_path, cv2.IMREAD_GRAYSCALE)   # overfocused (misaligned)

    if img1 is None or img2 is None:
        print(f"Warning: Failed to load images for {filename}. Skipping.")
        continue

    # SIFT feature detection
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    # Handle cases where no keypoints are detected
    if des1 is None or des2 is None:
        print(f"Warning: No keypoints detected for {filename}. Using cross-correlation.")
        # Fallback to cross-correlation
        result = cv2.matchTemplate(img1, img2, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(result)
        delta_x = max_loc[0]
        delta_y = max_loc[1]
    else:
        # Match descriptors with k=2 for ratio test
        matcher = cv2.DescriptorMatcher_create("BruteForce")
        matches = matcher.knnMatch(des1, des2, k=2)

        # Apply ratio test
        good_matches = []
        for match in matches:
            if len(match) == 2:
                m, n = match
                if m.distance < n.distance * 0.7:
                    good_matches.append(m)

        # Estimate translation even with very few matches, or use fallback
        if len(good_matches) >= 1:
            # Extract points
            points1 = np.array([kp1[m.queryIdx].pt for m in good_matches])
            points2 = np.array([kp2[m.trainIdx].pt for m in good_matches])
            delta_x = np.median(points1[:, 0] - points2[:, 0])
            delta_y = np.median(points1[:, 1] - points2[:, 1])
        else:
            print(f"Warning: No good matches for {filename}. Using cross-correlation.")
            # Fallback to cross-correlation
            result = cv2.matchTemplate(img1, img2, cv2.TM_CCOEFF_NORMED)
            _, _, _, max_loc = cv2.minMaxLoc(result)
            delta_x = max_loc[0]
            delta_y = max_loc[1]

    # Create translation matrix
    translation_matrix = np.array([[1, 0, delta_x], [0, 1, delta_y]], dtype=np.float32)

    # Warp overfocused image to align with underfocused
    height, width = img1.shape
    aligned_overfocused = cv2.warpAffine(img2, translation_matrix, (width, height))

    # Create composite image (blue: aligned overfocused, green: underfocused)
    composite_image = np.zeros((height, width, 3), dtype=np.uint8)
    composite_image[:, :, 0] = aligned_overfocused  # Blue channel
    composite_image[:, :, 1] = img1  # Green channel

    # Save composite image with original filename in composite_correction
    composite_path = os.path.join(composite_correction_dir, filename)
    cv2.imwrite(composite_path, composite_image)
    print(f"Processed {filename} and saved composite.")

print("Batch processing complete.")
