import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.fft import fft2, ifft2, fftshift, ifftshift
import os
import random
import json, csv
import shutil

def diamond_mask(radius, X, Y, aspect_ratio):
    H = np.abs(X / (2 * aspect_ratio)) + np.abs(Y) - radius / 2
    return H <= 0

def hexagon_mask(radius, X, Y):
    sqrt3 = np.sqrt(3)
    H = np.maximum(
        np.abs(X / 0.5) + np.abs(Y) - radius,
        np.abs(X) + np.abs(Y / sqrt3) - radius
    )
    return H <= 0

def octagon_mask(radius, X, Y):
    size = radius / np.sqrt(2)
    a = 1 + np.sqrt(2)
    H = np.maximum.reduce([
        np.abs(X) - size,
        np.abs(Y) - size,
        np.abs(X + Y) - a * radius / 2,
        np.abs(X - Y) - a * radius / 2
    ])
    return H <= 0

def rotate_grid(X, Y, angle):
    theta = np.radians(angle)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    X_rot = cos_theta * X - sin_theta * Y
    Y_rot = sin_theta * X + cos_theta * Y
    return X_rot, Y_rot

def project_faceted_void(radius, X, Y, shape_type, rotation_angle):
    X_rot, Y_rot = rotate_grid(X, Y, rotation_angle)
    
    if shape_type == "diamond":
        aspect_ratio = np.random.uniform(1, 1.7)
        mask = diamond_mask(radius, X_rot, Y_rot, aspect_ratio)
    elif shape_type == "hexagon":
        mask = hexagon_mask(radius, X_rot, Y_rot)
    elif shape_type == "octagon":
        mask = octagon_mask(radius, X_rot, Y_rot)
    else:
        mask = np.ones_like(X, dtype=bool)  # Default to all True if shape_type is unknown

    max_height = radius  # Central height
    r = np.sqrt(X**2 + Y**2)
    
    # Piecewise height profile
    z = np.piecewise(
        r,
        [r < 0.6 * radius, r >= 0.6 * radius],
        [lambda r: max_height, lambda r: max_height * (1 - (r - 0.6 * radius) / (0.6 * radius))]
    )
    z[~mask] = 0  # Apply the corresponding mask to zero out values outside the desired shape
    
    return z

def project_warped_spherical_void(radius, X, Y):
    major_aspect_ratio = np.random.uniform(1, 1.5)
    minor_aspect_ratio = np.random.uniform(1, 1.5)
    
    ellipse_mask = ((X / (radius * minor_aspect_ratio)) ** 2 + (Y / (radius * major_aspect_ratio)) ** 2) <= 1
    
    max_height = radius  # Central height
    r = np.sqrt((X / minor_aspect_ratio) ** 2 + (Y / major_aspect_ratio) ** 2)
    z = np.sqrt(np.maximum(0, radius**2 - r**2))
    z[~ellipse_mask] = 0  # Apply the elliptical mask
    
    return z

def generate_bubble_phase_profile_2d(radius, grid_size, pixel_size, V0, E, p, shape_type, rotation_angle):
    max_radius = radius * 1.5  # Factorize by max potential aspect ratio
    grid_range = np.linspace(-max_radius, max_radius, grid_size)
    X, Y = np.meshgrid(grid_range, grid_range)
    z = np.zeros_like(X)
    
    if shape_type == "spherical":
        mask = (X**2 + Y**2) <= radius**2
        z = np.sqrt(np.maximum(0, radius**2 - X**2 - Y**2))
        z[~mask] = 0
    elif shape_type == "warped":
        z = project_warped_spherical_void(radius, X, Y)
    elif shape_type in ["diamond", "hexagon", "octagon"]:
        z = project_faceted_void(radius, X, Y, shape_type, rotation_angle)
    
    if np.max(z) != 0:
        z = z * (radius / np.max(z))
    
    phase_shift = 2 * np.pi * V0 * z / E
    absorption = p * z
    bubble_profile = np.exp(absorption - 1j * phase_shift)
    return bubble_profile, z

def is_position_valid(existing_cavities, x_pos, y_pos, void_radius_nm, pixel_size_nm):
    buffer_distance = 5  # Define a padding/buffer distance between cavities
    for (existing_x, existing_y, existing_radius) in existing_cavities:
        distance = np.sqrt((x_pos - existing_x) ** 2 + (y_pos - existing_y) ** 2)
        if distance < (void_radius_nm + existing_radius + buffer_distance / pixel_size_nm):
            return False
    return True

def add_ccd_noise(image, shot_noise_level=np.random.uniform(5, 20), gaussian_noise_level=np.random.uniform(0, 0.01)):
    image = image - image.min()
    image = image / image.max()

    # Convert target SNR in dB to a linear scale
    '''
    signal_power = np.mean(image**2)
    snr_linear = 10 ** (target_snr_db / 10.0)
    noise_power = signal_power / snr_linear
    gaussian_noise_std = np.sqrt(noise_power)
    
    # Add Poisson + Gaussian noise
    noisy_image = np.random.poisson(image * 255.0) / 255.0
    gaussian_noise = np.random.normal(0, gaussian_noise_std, image.shape)
    noisy_image += gaussian_noise
    '''
    noisy_image = np.random.poisson(image * 255.0 * shot_noise_level) / (255.0 * shot_noise_level)
    gaussian_noise = np.random.normal(0, gaussian_noise_level, image.shape)
    noisy_image = noisy_image + gaussian_noise
    noisy_image = np.clip(noisy_image, 0, 1)
    noisy_image = (noisy_image * 255).astype(np.uint8)
    return noisy_image

def simulate_dynamical_contrast(image_size, image_folder='./real_backgrounds/'):
    if random.random() < 0.5:
        # Perform the current calculations
        sigma = np.random.uniform(0.01, 0.10) * image_size
        features = np.random.randn(image_size, image_size) * 0.1
        features = gaussian_filter(features, sigma=sigma)
    else:
        # Import and resize an image from the specified folder
        image_files = [f for f in os.listdir(image_folder) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))]
        if not image_files:
            raise FileNotFoundError("No images found in the specified folder")

        selected_image_file = random.choice(image_files)
        image_path = os.path.join(image_folder, selected_image_file)
        features = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if features is None:
            raise ValueError(f"Failed to read the image from {image_path}")

        # Resize the image to the target image size
        features = cv2.resize(features, (image_size, image_size), interpolation=cv2.INTER_AREA if features.shape[0] > image_size else cv2.INTER_LINEAR)
        
        # Normalize the imported image to match the range of simulated features
        features = (features - features.min()) / (features.max() - features.min() + 1e-7) * 0.1

    return features

def create_and_process_image(total_wave_profile, defocus_distance_nm, electron_wavelength_nm, pixel_size_nm, image_size, dynamical_contrast_features):
    propagated_wave_profile = fresnel_propagate_2d(total_wave_profile, defocus_distance_nm, electron_wavelength_nm, pixel_size_nm)
    phase_contrast_intensities = calculate_intensities(propagated_wave_profile)

    smoothed_intensities = gaussian_filter(phase_contrast_intensities, sigma=6)

    dynamical_contrast_normalized = (dynamical_contrast_features - dynamical_contrast_features.min()) / (dynamical_contrast_features.max() - dynamical_contrast_features.min())
    phase_contrast_intensities_normalized = (smoothed_intensities - smoothed_intensities.min()) / (smoothed_intensities.max() - smoothed_intensities.min())

    # Define weights for blending
    w_phase = 0.4
    w_dynamical = 0.8

    blended_image = w_phase * phase_contrast_intensities_normalized + w_dynamical * dynamical_contrast_normalized
    blended_image_normalized = (blended_image - blended_image.min()) / (blended_image.max() - blended_image.min())

    final_image_gray = blended_image_normalized.astype(np.float32)
    final_image_noisy = add_ccd_noise(final_image_gray) 

    # Increase contrast to make cavities more visible
    final_image_noisy = (final_image_noisy - final_image_noisy.min()) / (final_image_noisy.max() - final_image_noisy.min())
    final_image_noisy = cv2.convertScaleAbs(final_image_noisy, alpha=(255.0))

    return final_image_noisy

def overlay_mask_on_image(image, binary_mask, color=(255, 0, 0), alpha=0.5):
    if len(image.shape) == 2:  # If the image is grayscale
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    mask = np.zeros_like(image)
    mask[binary_mask > 0] = color

    overlaid_image = cv2.addWeighted(image, 1 - alpha, mask, alpha, 0)
    return overlaid_image

def make_polygon_labels_and_save_image(z_profiles, image, target_folder, image_name="image.png", mask_color=(255, 0, 0), mask_alpha=0.5):
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)

    # Save the final image
    image_path = os.path.join(target_folder, image_name)
    cv2.imwrite(image_path, image)

    binary_mask = np.zeros_like(image, dtype=np.uint8)

    # Save the labels as polygon segmentation
    labels = []
    for (x_start, y_start, z) in z_profiles:
        height, width = z.shape
        if width == 0 or height == 0:
            continue

        # Threshold for the Fresnel fringe approximation
        threshold_height = np.max(z) * 1e-4

        _, binary = cv2.threshold((z > threshold_height).astype(np.uint8), 0, 1, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            binary, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            if len(contour) < 3:
                continue  # Skip if the contour is not a polygon

            contour = contour.reshape(-1, 2)
            polygon_points = []

            for point in contour:
                x, y = point
                # Normalize coordinates
                x_norm = (x + x_start) / image.shape[1]
                y_norm = (y + y_start) / image.shape[0]

                polygon_points.append(f"{x_norm:.6f} {y_norm:.6f}")

            labels.append(f"0 {' '.join(polygon_points)}")

            # Add polygon to binary mask
            contour[:, 0] += x_start
            contour[:, 1] += y_start
            cv2.fillPoly(binary_mask, [contour], 1)

    # Write the labels to a file
    labels_file_path = os.path.join(target_folder, os.path.splitext(image_name)[0] + ".txt")
    with open(labels_file_path, "w") as labels_file:
        labels_file.write("\n".join(labels))

    # Overlay the binary mask on the original image
    overlaid_image = overlay_mask_on_image(image, binary_mask, color=mask_color, alpha=mask_alpha)

    # Save the overlaid image
    overlaid_image_path = os.path.join(target_folder, os.path.splitext(image_name)[0] + "_overlay.png")
    cv2.imwrite(overlaid_image_path, overlaid_image)

def fresnel_propagate_2d(wave_profile, defocus_distance, wavelength, pixel_size):
    k = 2 * np.pi / wavelength
    N = wave_profile.shape[0]
    dx = pixel_size

    # Construct spatial frequency vectors
    fx = np.fft.fftfreq(N, dx)
    fx = np.fft.fftshift(fx)
    FX, FY = np.meshgrid(fx, fx)

    # Calculate the transfer function for Fresnel diffraction
    H = np.exp(1j * k * defocus_distance) * np.exp(-1j * np.pi * wavelength * defocus_distance * (FX**2 + FY**2))
    
    # Fourier transform of the initial wave profile
    wave_profile_ft = fftshift(fft2(ifftshift(wave_profile)))
    
    # Apply the transfer function in Fourier space
    wave_profile_propagated_ft = wave_profile_ft * H
    
    # Inverse Fourier transform to get the propagated wave profile
    wave_profile_propagated = ifftshift(ifft2(fftshift(wave_profile_propagated_ft)))
    
    return wave_profile_propagated

def calculate_intensities(wave_profile):
    intensities = np.abs(wave_profile)**2
    return intensities

def apply_motion_blur(image, max_shift=5):
    """Applies random motion blur by shifting the image using an affine transformation."""
    h, w = image.shape[:2]

    # Generate random shifts
    shift_x = random.randint(-max_shift, max_shift)
    shift_y = random.randint(-max_shift, max_shift)

    # Define the affine transformation matrix for translation
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])

    # Apply translation with border handling
    blurred_image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Apply a slight Gaussian blur for realism
    #blurred_image = cv2.GaussianBlur(blurred_image, (5, 5), 0)

    return blurred_image, M  # Return the blurred image and ground truth shift values

def apply_elastic_transform(image, alpha, sigma, random_state=None):
    """
    Applies elastic deformation to an image.
    
    Args:
        image: Numpy array (grayscale or color).
        alpha: Scaling factor that controls the intensity of the deformation.
        sigma: Smoothing factor (Gaussian std dev) that controls the stiffness.
        random_state: Seed for reproducibility.
        
    Returns:
        distorted_image: The deformed image.
        flow_field: The (dx, dy) displacement field for ground truth.
    """
    if random_state is None:
        random_state = np.random.RandomState(None)

    shape = image.shape[:2]
    
    # 1. Generate random displacement fields (dx, dy)
    dx = random_state.rand(*shape) * 2 - 1
    dy = random_state.rand(*shape) * 2 - 1

    # 2. Smooth the fields (this creates the "elastic" consistency)
    # We multiply by sigma to keep magnitude consistent after smoothing
    dx = gaussian_filter(dx, sigma, mode="constant", cval=0)
    dy = gaussian_filter(dy, sigma, mode="constant", cval=0)

    # This ensures 'alpha' is the actual pixel shift amount.
    dx_max = np.max(np.abs(dx))
    dy_max = np.max(np.abs(dy))
    
    # Avoid division by zero
    if dx_max > 0: dx /= dx_max
    if dy_max > 0: dy /= dy_max

    # 4. Scale by alpha (Now alpha = real pixel shift)
    dx *= alpha
    dy *= alpha

    # 3. Create the meshgrid of coordinates
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    
    # 4. Apply displacements to the grid
    # indices maps: where should the pixel at (row, col) come from?
    map_x = np.float32(x + dx)
    map_y = np.float32(y + dy)

    # 5. Remap the image using bicubic interpolation
    # BORDER_REFLECT helps maintain continuity at edges without black borders
    distorted_image = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    # Return the flow field (dx, dy) as ground truth. 
    # Important: INR needs to learn this field, not just a single vector.
    flow_field = np.stack((dx, dy), axis=-1) 

    return distorted_image, flow_field

def main():
    image_size = 1024
    pixel_size_nm = 0.2
    electron_energy_keV = 200.0
    mean_inner_potential_V0 = 20.7

    # Clean previous outputs so file indexes don't mix across runs.
    # (You asked to clear before regenerating.)
    for d in [
        "drift_meta",
        "over_focused",
        "under_focused",
        "labels",
        "composite_over_under",
        "composite_misaligned",
        "over_misaligned",
    ]:
        if os.path.exists(d):
            shutil.rmtree(d)

    for image_index in range(100):
        num_cavities = np.random.randint(3, 30) #10, 40
        mean_void_diameter = np.random.uniform(3.0, 10.0) # 3.0, 10.0 small 1.5, 6.0
        std_void_diameter = np.random.uniform(3.0, 7.0) # 3.0, 7.0 small 1.0, 3.0
        # Mix switches:
        # - A: for paper interpretability, force focal change on every image
        # - Avoid easy case: ensure at least one geometric distortion (rigid or elastic) is present.
        do_focal = True
        do_rigid = (random.random() < (1.0 / 3.0))
        do_elastic = (random.random() < (1.0 / 3.0))
        while (not do_rigid) and (not do_elastic):
            do_rigid = (random.random() < (1.0 / 3.0))
            do_elastic = (random.random() < (1.0 / 3.0))

        defocus_amount = np.random.uniform(.1, 1.5) # .1, 1.5  (non-focal baseline)

        # Focal change generation:
        # You asked: drift_error is in micrometers, so we treat it as micro and convert to nm.
        if do_focal:
            base_defocus = np.random.uniform(0.1, 1.5)
            drift_error = np.random.uniform(2.0, 5.0)
            # Overfocus (Blurred) / Underfocus (Sharp)
            defocus_distance_nm1 = (base_defocus + drift_error) * 1e3  # micro -> nm
            defocus_distance_nm2 = (-base_defocus) * 1e3               # micro -> nm
        else:
            defocus_distance_nm1 = defocus_amount * 1e3  # Convert micrometers to nanometers
            defocus_distance_nm2 = -defocus_amount * 1e3
        electron_energy = electron_energy_keV * 1e3  # Convert to eV
        electron_wavelength_nm = 12.398 / np.sqrt(electron_energy * (electron_energy + 1022))  # Corrected calculation

        abs_param_p = 2.5e-7  # Absorption parameter p
        total_wave_profile = np.ones((image_size, image_size), dtype=complex)
        existing_cavities = []
        
        # To store all z profiles for all cavities
        z_profiles = []

        # Define shape types and their respective weights
        shape_types = ["spherical", "warped", "diamond", "hexagon", "octagon"]
        shape_probabilities = [0.4, 0.4, 0.07, 0.07, 0.06]  # Probabilities should sum to 1
        selected_shape_type = np.random.choice(shape_types, p=shape_probabilities)
        rotation_angle = np.random.uniform(0, 360)

        for _ in range(num_cavities):
            placed = False
            while not placed:
                void_diameter_nm = np.random.normal(mean_void_diameter, std_void_diameter)
                void_radius_nm = void_diameter_nm / 2.0
                grid_size = max(5, int(2 * void_radius_nm * 1.5 / pixel_size_nm)) #3

                if grid_size % 2 == 0:
                    grid_size += 1

                bubble_profile, z = generate_bubble_phase_profile_2d(void_radius_nm, grid_size, pixel_size_nm, mean_inner_potential_V0, electron_energy, abs_param_p, selected_shape_type, rotation_angle)
                half_grid = grid_size // 2

                x_pos = np.random.randint(half_grid, image_size - half_grid)
                y_pos = np.random.randint(half_grid, image_size - half_grid)

                if is_position_valid(existing_cavities, x_pos, y_pos, void_radius_nm, pixel_size_nm):
                    existing_cavities.append((x_pos, y_pos, void_radius_nm))
                    x_start = x_pos - half_grid
                    x_end = x_pos + half_grid + 1
                    y_start = y_pos - half_grid
                    y_end = y_pos + half_grid + 1

                    if x_end - x_start != bubble_profile.shape[0] or y_end - y_start != bubble_profile.shape[1]:
                        bubble_profile = bubble_profile[:(x_end - x_start), :(y_end - y_start)]
                        z = z[:(x_end - x_start), :(y_end - y_start)]

                    total_wave_profile[y_start:y_end, x_start:x_end] *= bubble_profile
                    z_profiles.append((x_start, y_start, z))
                    placed = True

        # defocus_distance_nm1 / defocus_distance_nm2 were computed above based on do_focal.
        
        # Generate dynamical contrast features once per image
        dynamical_contrast_features = simulate_dynamical_contrast(image_size)

        final_image_noisy1 = create_and_process_image(total_wave_profile, defocus_distance_nm1, electron_wavelength_nm, pixel_size_nm, image_size, dynamical_contrast_features)
        final_image_noisy2 = create_and_process_image(total_wave_profile, defocus_distance_nm2, electron_wavelength_nm, pixel_size_nm, image_size, dynamical_contrast_features)
        
        # Build “moving/over” as a mix of rigid/elastic/focal.
        # Note: focal is already applied via defocus distances above (it affects both over/under).
        misaligned_overfocus = final_image_noisy1

        # flow_field/meta:
        # - If elastic is applied: flow_field is the elastic displacement field.
        # - Else if rigid is applied: use a constant translation flow field.
        # - Else: use zeros.
        flow_field = np.zeros((image_size, image_size, 2), dtype=np.float32)
        distortion_type = "none"
        alpha = 0.0
        sigma = 0.0

        rigid_shift_x = 0.0
        rigid_shift_y = 0.0
        if do_rigid:
            # max_shift kept at 20 as requested; the shift_x/shift_y are randomized inside the function.
            misaligned_overfocus, M = apply_motion_blur(misaligned_overfocus, max_shift=20)
            rigid_shift_x = float(M[0, 2])
            rigid_shift_y = float(M[1, 2])
            flow_field[..., 0] = rigid_shift_x
            flow_field[..., 1] = rigid_shift_y
            distortion_type = "rigid_affine"

        if do_elastic:
            # alpha controls magnitude; sigma controls smoothness.
            alpha = float(np.random.uniform(20, 40))
            sigma = float(np.random.uniform(40, 60))
            misaligned_overfocus, flow_elastic = apply_elastic_transform(
                misaligned_overfocus,
                alpha=alpha,
                sigma=sigma,
            )
            flow_field = flow_elastic.astype(np.float32)
            # If both rigid+elastic are enabled, add rigid translation into flow field as well.
            if do_rigid:
                flow_field[..., 0] += rigid_shift_x
                flow_field[..., 1] += rigid_shift_y
            distortion_type = "elastic_nonlinear"

        # If only focal is enabled (no rigid/elastic), set a readable distortion_type.
        if (not do_rigid) and (not do_elastic) and do_focal:
            distortion_type = "focal_only"

        base_name = f"image_{image_index + 1}"
        '''
        # 1) Extract image-scale shift (pixels at 1024×1024)
        dx_img = int(M[0, 2])
        dy_img = int(M[1, 2])

        # 2) Convert to feature-scale (e.g., your 256×256 features / INR resolution)
        R = 256                 # your INR/det output resolution
        imgsz = image_size      # 1024 in your script
        dx_feat = dx_img * (R / float(imgsz))
        dy_feat = dy_img * (R / float(imgsz))

        # 3) Convert to normalized INR coord offsets in [-1,1]
        dx_norm = 2.0 * dx_feat / (R - 1)
        dy_norm = 2.0 * dy_feat / (R - 1)
        '''
        drift_dir = "drift_meta"
        os.makedirs(drift_dir, exist_ok=True)

        flow_path = os.path.join(drift_dir, f"{base_name}_flow.npy")
        np.save(flow_path, flow_field)
        '''
        meta = {
            "image_id": base_name,          # e.g., "image_17"
            "img_res": int(imgsz),          # 1024
            "feature_res": int(R),          # 256
            "dx_img_px": int(dx_img),
            "dy_img_px": int(dy_img),
            "dx_feat_px": float(dx_feat),
            "dy_feat_px": float(dy_feat),
            "dx_norm_coord": float(dx_norm),
            "dy_norm_coord": float(dy_norm)
        }
        '''
        meta = {
            "image_id": base_name,
            # For robustness test generation, meta is mainly a safeguard (so variables always exist).
            # distortion_type is set based on which geometric distortions were applied on the over-moving channel.
            "distortion_type": distortion_type,
            "alpha": float(alpha),
            "sigma": float(sigma),
            "flow_file": f"{base_name}_flow.npy"
        }

        with open(os.path.join(drift_dir, f"{base_name}.json"), "w") as f:
            json.dump(meta, f, indent=2)

        csv_path = os.path.join(drift_dir, "drift_gt.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(meta.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(meta)

        # Create necessary directories if they don't already exist
        if not os.path.exists("over_focused"):
            os.makedirs("over_focused")

        if not os.path.exists("under_focused"):
            os.makedirs("under_focused")

        if not os.path.exists("labels"):
            os.makedirs("labels")

        if not os.path.exists("composite_over_under"):
            os.makedirs("composite_over_under")

        if not os.path.exists("composite_misaligned"):
            os.makedirs("composite_misaligned")

        if not os.path.exists("over_misaligned"):
            os.makedirs("over_misaligned")
        '''
        if not os.path.exists("blur"):
            os.makedirs("blur")
        '''
        # Save individual images
        over_focused_path = os.path.join("over_focused", f"{base_name}.png")
        under_focused_path = os.path.join("under_focused", f"{base_name}.png")
        composite_path = os.path.join("composite_over_under", f"{base_name}.png")
        misaligned_path = os.path.join("composite_misaligned", f"{base_name}.png")
        over_misaligned_path = os.path.join("over_misaligned", f"{base_name}.png")
        #blur_path = os.path.join("blur", f"{base_name}.png")

        cv2.imwrite(over_focused_path, final_image_noisy1)
        cv2.imwrite(under_focused_path, final_image_noisy2)
        cv2.imwrite(over_misaligned_path, misaligned_overfocus)

        # Save labels and overlaid masks
        make_polygon_labels_and_save_image(z_profiles, final_image_noisy2, "labels", image_name=f"{base_name}.png", mask_color=(0, 0, 255), mask_alpha=0.5)

        # Create and save composite image
        composite_image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        composite_image[:, :, 0] = final_image_noisy1
        composite_image[:, :, 1] = final_image_noisy2
        cv2.imwrite(composite_path, composite_image)

        misalign_image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        misalign_image[:, :, 0] = misaligned_overfocus
        misalign_image[:, :, 1] = final_image_noisy2
        cv2.imwrite(misaligned_path, misalign_image)
        '''
        blur_image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        blur_image[:, :, 0] = blurred_overfocus
        blur_image[:, :, 1] = final_image_noisy2
        cv2.imwrite(blur_path, blur_image)
        '''
        print(f"Saved image set {image_index + 1}")

if __name__ == "__main__":
    main()